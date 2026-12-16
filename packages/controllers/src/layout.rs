//! A controller of the parallel layout: the tensor and data parallel sizes chosen by how many
//! requests run and what each layout measured at as many.
//!
//! The best layout changes with concurrency: one wide tensor-parallel replica serves a few
//! requests fastest, several narrower replicas serve many with more throughput. The controller is
//! given the layouts it chooses among, each a tensor and a data parallel size, and the bounds that
//! divide the running requests into ranges.
//!
//! **Applicability.** This controller applies only to deployments that describe their parallel
//! layout through `tensor_parallel_size` and `data_parallel_size`, because those are the two
//! options it reads and modifies. Deployments whose options do not match any listed `(tp, dp)`
//! pair (or that define custom explicit worker-group layouts) are left untouched.
//!
//! Every period (outside update trials and lifecycle-event bursts) it reads the median of the
//! running requests over the last `window` (`hlse_scheduler_running_requests`) and the output
//! token rate over the last period (`generation_tokens_total`, vLLM's counter, which every
//! scheduler advances by the tokens its steps commit, so the rate is the tokens generated within
//! the period, running requests' included). The layout that serves is the one whose sizes the
//! options state; once it has served for a whole `window`, the rate is averaged into its record
//! for the range the running requests fall in, and every measured `(layout, range)` throughput is
//! published as the [`THROUGHPUT`] gauge metric (`hlse_layout_tokens_per_second`) labeled by
//! `tensor_parallel_size`, `data_parallel_size`, and `range`.
//!
//! Once the serving layout has at least `samples` readings in the active range:
//!
//! - If another listed layout has not yet been measured or tried in that range, the controller
//!   marks it tried and proposes it once. Total exploration proposals are therefore strictly
//!   bounded by `layouts.len() * (running.len() + 1)`.
//! - Once every listed layout in that range has been tried, the controller switches only when
//!   another measured layout's throughput exceeds the serving layout's by strictly more than
//!   `margin`, and reuses existing records without re-exploring when load returns to a previously
//!   measured range.
//!
//! The records and exploration state persist across epoch updates, engine faults, and daemon
//! restarts through [`hlse::Checkpointable`]. A change of layout is an ordinary epoch update whose
//! engines start beside the serving ones.
//!
//! Register this controller in a deployment's `main` via [`register`].

use std::collections::{BTreeMap, BTreeSet};

use hlse::controller::Controller;
use hlse::options::Options;
use hlse::register;
use hlse::stats::stats;
use hlse::time::Duration;

use crate::MIN_OBSERVATION_BUCKET;

/// The series of the deployment's running requests.
pub const RUNNING: &str = "hlse_scheduler_running_requests";

/// The counter of the deployment's generated tokens, advanced as the schedulers commit them.
pub const TOKENS: &str = "generation_tokens_total";

/// Gauge metric publishing the measured token throughput for each `(layout, range)` pair,
/// labeled with `tensor_parallel_size`, `data_parallel_size`, and `range`.
pub const THROUGHPUT: &str = "hlse_layout_tokens_per_second";

/// The layouts the controller chooses among and how it compares them: the controller's
/// parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    /// Each layout as its tensor parallel size and data parallel size.
    pub layouts: Vec<(u32, u32)>,
    /// The ascending bounds of the ranges of running requests: `[16.0, 64.0]` divides them into
    /// below 16, 16 to below 64, and 64 or more.
    pub running: Vec<f64>,
    /// The span the running requests are read over, and that a layout serves before its
    /// throughput counts.
    pub window: Duration,
    /// How much higher another layout's throughput must be, as a fraction of the serving
    /// layout's, for the controller to change to it.
    pub margin: f64,
    /// The values a record averages before it is compared.
    pub samples: u64,
    /// The weight of each new throughput in a record's moving average.
    pub weight: f64,
}

/// A moving average and how many values it took.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Ewma {
    mean: f64,
    samples: u64,
}

impl Ewma {
    /// Takes `value` into the average with weight `weight`; the first value is the average.
    fn update(&mut self, value: f64, weight: f64) {
        self.mean = match self.samples {
            0 => value,
            _ => self.mean + weight * (value - self.mean),
        };
        self.samples += 1;
    }
}

/// The controller and its records.
pub struct Parallelism {
    bounds: Bounds,
    period: Duration,
    /// The throughput each layout measured, by its index in `bounds.layouts` and the range.
    records: BTreeMap<(usize, usize), Ewma>,
    /// `(layout, range)` pairs already tried or measured in that range so exploration is finite.
    tried: BTreeSet<(usize, usize)>,
    /// The layout that served at the last call and the call it was first seen serving at.
    serving: Option<(usize, u64)>,
    /// The calls made so far: the controller's clock, a period a call.
    calls: u64,
}

impl Parallelism {
    /// The controller of `bounds`, sampling at `bounds.window` (at least one observation bucket),
    /// with nothing measured.
    pub fn new(bounds: Bounds) -> Self {
        let period = bounds.window.max(MIN_OBSERVATION_BUCKET);
        Self::with_period(bounds, period)
    }

    /// The controller of `bounds`, sampling every `period` (at least one observation bucket), with
    /// nothing measured.
    ///
    /// # Panics
    ///
    /// Panics if `bounds.weight` is non-finite or outside `(0.0, 1.0]`, `bounds.margin` is
    /// non-finite or negative, any layout has `tp == 0` or `dp == 0`, or `bounds.running` is
    /// non-finite or not strictly ascending.
    pub fn with_period(bounds: Bounds, period: Duration) -> Self {
        assert!(
            bounds.weight.is_finite() && bounds.weight > 0.0 && bounds.weight <= 1.0,
            "Parallelism bounds.weight must be finite and in (0.0, 1.0], got {}",
            bounds.weight
        );
        assert!(
            bounds.margin.is_finite() && bounds.margin >= 0.0,
            "Parallelism bounds.margin must be finite and >= 0.0, got {}",
            bounds.margin
        );
        assert!(
            bounds.layouts.iter().all(|&(tp, dp)| tp > 0 && dp > 0),
            "Parallelism bounds.layouts entries must have positive (tp, dp), got {:?}",
            bounds.layouts
        );
        assert!(
            bounds.running.iter().all(|v| v.is_finite())
                && bounds.running.windows(2).all(|w| w[0] < w[1]),
            "Parallelism bounds.running must be finite and strictly ascending, got {:?}",
            bounds.running
        );
        Self {
            bounds,
            period: period.max(MIN_OBSERVATION_BUCKET),
            records: BTreeMap::new(),
            tried: BTreeSet::new(),
            serving: None,
            calls: 0,
        }
    }

    /// The record of layout `layout` in `range`, when it averages enough values to compare.
    fn record(&self, layout: usize, range: usize) -> Option<f64> {
        let record = self.records.get(&(layout, range))?;
        let required = self.bounds.samples.max(1);
        (record.samples >= required).then_some(record.mean)
    }

    /// Publishes every measured `(layout, range)` throughput as [`THROUGHPUT`] gauges.
    fn publish_metrics(&self) {
        for (&(layout_idx, range_idx), record) in &self.records {
            if record.samples == 0 || !record.mean.is_finite() {
                continue;
            }
            let Some(&(tp, dp)) = self.bounds.layouts.get(layout_idx) else {
                continue;
            };
            let tp = tp.to_string();
            let dp = dp.to_string();
            let range = range_idx.to_string();
            hlse::gauge!(
                THROUGHPUT,
                "tensor_parallel_size" => tp.as_str(),
                "data_parallel_size" => dp.as_str(),
                "range" => range.as_str(),
            )
            .set(record.mean);
        }
    }

    /// Returns `options` with `tensor_parallel_size` and `data_parallel_size` set to `layout`.
    fn propose(&self, options: &Options, layout: usize) -> Options {
        let (tensor_parallel_size, data_parallel_size) = self.bounds.layouts[layout];
        Options {
            tensor_parallel_size,
            data_parallel_size,
            ..options.clone()
        }
    }
}

/// Magic header and version tag for [`Parallelism`] checkpoint snapshots.
const CHECKPOINT_MAGIC: [u8; 4] = *b"LAYT";
const CHECKPOINT_VERSION: u8 = 3;

/// Wire payload stored by [`Parallelism`] through [`hlse::encode_checkpoint`]:
/// `(calls, serving, records, tried)`.
type LayoutCheckpoint = (
    u64,
    Option<(u64, u64)>,
    Vec<(u64, u64, u64, u64)>,
    Vec<(u64, u64)>,
);

impl hlse::Checkpointable for Parallelism {
    fn save(&mut self) -> Vec<u8> {
        let serving = self.serving.map(|(layout, since)| (layout as u64, since));
        let records = self
            .records
            .iter()
            .map(|(&(layout, range), record)| {
                (
                    layout as u64,
                    range as u64,
                    record.mean.to_bits(),
                    record.samples,
                )
            })
            .collect();
        let tried = self
            .tried
            .iter()
            .map(|&(layout, range)| (layout as u64, range as u64))
            .collect();
        let payload: LayoutCheckpoint = (self.calls, serving, records, tried);
        hlse::encode_checkpoint(CHECKPOINT_MAGIC, CHECKPOINT_VERSION, &payload)
    }

    fn restore(&mut self, state: Vec<u8>) {
        let Some((calls, serving, raw_records, raw_tried)) =
            hlse::decode_checkpoint::<LayoutCheckpoint>(
                CHECKPOINT_MAGIC,
                CHECKPOINT_VERSION,
                &state,
            )
        else {
            return;
        };
        let layout_count = self.bounds.layouts.len();
        let range_count = self.bounds.running.len() + 1;
        let serving = match serving {
            Some((layout, since)) => {
                let Ok(layout) = usize::try_from(layout) else {
                    return;
                };
                (layout < layout_count).then_some((layout, since))
            }
            None => None,
        };
        let mut records = BTreeMap::new();
        for (layout, range, mean_bits, samples) in raw_records {
            let (Ok(layout), Ok(range)) = (usize::try_from(layout), usize::try_from(range)) else {
                return;
            };
            if layout < layout_count && range < range_count {
                let mean = f64::from_bits(mean_bits);
                if mean.is_finite() {
                    records.insert((layout, range), Ewma { mean, samples });
                }
            }
        }
        let mut tried = BTreeSet::new();
        for (layout, range) in raw_tried {
            let (Ok(layout), Ok(range)) = (usize::try_from(layout), usize::try_from(range)) else {
                return;
            };
            if layout < layout_count && range < range_count {
                tried.insert((layout, range));
            }
        }
        self.calls = calls;
        self.serving = serving;
        self.records = records;
        self.tried = tried;
    }
}

impl Controller for Parallelism {
    fn period(&self) -> Duration {
        self.period
    }

    fn tune(&mut self, options: &Options) -> Option<Options> {
        // Do not judge update trials (returning kept options rolls a trial back) and do not
        // advance measurement periods on out-of-band lifecycle event bursts.
        if hlse::controller::trial().is_some() || !hlse::controller::events().is_empty() {
            self.publish_metrics();
            return None;
        }

        self.calls = self.calls.saturating_add(1);

        let sizes = (options.tensor_parallel_size, options.data_parallel_size);
        let current = self
            .bounds
            .layouts
            .iter()
            .position(|layout| *layout == sizes);
        if self.serving.map(|(layout, _)| layout) != current {
            self.serving = current.map(|layout| (layout, self.calls));
        }
        let Some((serving, since)) = self.serving else {
            self.publish_metrics();
            return None;
        };

        // The range the running requests fall in; an idle server emits `running == 0.0` and
        // `rate == 0.0` every second and must neither record 0.0 throughput nor explore layouts.
        let running = stats(RUNNING).window(self.bounds.window).p50();
        if !running.is_finite() || running <= 0.0 {
            self.publish_metrics();
            return None;
        }
        let range = self
            .bounds
            .running
            .partition_point(|&bound| bound <= running);

        // The throughput counts once the whole window of running requests was this layout's.
        let period_ns = u64::try_from(self.period.as_nanos()).unwrap_or(u64::MAX);
        let served =
            Duration::from_nanos(period_ns.saturating_mul(self.calls.saturating_sub(since)));
        if served >= self.bounds.window {
            let throughput = stats(TOKENS).window(self.period).rate();
            if throughput.is_finite() && throughput >= 0.0 {
                let weight = self.bounds.weight;
                self.records
                    .entry((serving, range))
                    .or_default()
                    .update(throughput, weight);
            }
        }

        self.publish_metrics();

        // Finish collecting enough readings for the currently serving layout in this range before
        // exploring or switching away.
        let own = self.record(serving, range)?;
        self.tried.insert((serving, range));

        // Try each unmeasured layout in this range at most once (bounded by layouts * ranges).
        if let Some(unmeasured) = (0..self.bounds.layouts.len()).find(|&layout| {
            layout != serving
                && self.record(layout, range).is_none()
                && !self.tried.contains(&(layout, range))
        }) {
            self.tried.insert((unmeasured, range));
            return Some(self.propose(options, unmeasured));
        }

        // Once every layout in this range has been tried, switch only when another measured
        // layout exceeds the serving layout's throughput by strictly more than `margin`.
        let (best, measured) = (0..self.bounds.layouts.len())
            .filter(|&layout| layout != serving)
            .filter_map(|layout| Some((layout, self.record(layout, range)?)))
            .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
        if measured <= own * (1.0 + self.bounds.margin) {
            return None;
        }

        Some(self.propose(options, best))
    }
}

/// Registers the controller `layout` with `bounds`.
pub fn register(bounds: Bounds) {
    register::policy::controller("layout", Parallelism::new(bounds));
}

#[cfg(test)]
mod tests {
    use hlse::Checkpointable;
    use hlse::controller::{Event, Trial, TrialPhase};
    use hlse::time::{Instant, secs};
    use hlse_testing::Base;

    use super::*;

    fn bounds() -> Bounds {
        Bounds {
            layouts: vec![(2, 1), (1, 2)],
            running: vec![16.0],
            window: secs(60),
            margin: 0.05,
            samples: 1,
            weight: 0.5,
        }
    }

    fn tune_layout(
        base: &mut Base,
        layout: &mut Parallelism,
        tp: u32,
        dp: u32,
    ) -> Option<(u32, u32)> {
        base.options_mut().tensor_parallel_size = tp;
        base.options_mut().data_parallel_size = dp;
        let options = base.options_mut().clone();
        base.run(|| layout.tune(&options))
            .map(|next| (next.tensor_parallel_size, next.data_parallel_size))
    }

    fn gauge_value(base: &Base, tp: u32, dp: u32, range: usize) -> Option<f64> {
        let tp = tp.to_string();
        let dp = dp.to_string();
        let range = range.to_string();
        base.metrics()
            .iter()
            .rev()
            .find(|metric| {
                metric.kind == 1
                    && metric.name == THROUGHPUT
                    && metric
                        .labels
                        .iter()
                        .any(|(k, v)| k == "tensor_parallel_size" && v == &tp)
                    && metric
                        .labels
                        .iter()
                        .any(|(k, v)| k == "data_parallel_size" && v == &dp)
                    && metric
                        .labels
                        .iter()
                        .any(|(k, v)| k == "range" && v == &range)
            })
            .map(|metric| metric.value)
    }

    /// Explores every unmeasured layout in a range once (strictly bounded by layouts * ranges),
    /// then switches only when another layout's measured throughput exceeds serving by more than
    /// `margin`; options of no listed layout are left alone.
    #[test]
    fn explores_each_unmeasured_layout_once_then_switches_only_past_margin() {
        let mut base = Base::default();
        let mut layout = Parallelism::new(Bounds {
            layouts: vec![(4, 1), (2, 2), (1, 4)],
            running: vec![16.0],
            window: secs(60),
            margin: 0.10,
            samples: 1,
            weight: 0.5,
        });
        base.series(RUNNING, 32.0);

        // (4, 1) serves its first window, measures 100 tok/s, and immediately proposes untried (2, 2).
        base.series(TOKENS, 100.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 4, 1), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 4, 1), Some((2, 2)));

        // (2, 2) serves its window, measures 130 tok/s, and proposes untried (1, 4).
        base.series(TOKENS, 130.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 2), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 2), Some((1, 4)));

        // (1, 4) serves its window and measures 125 tok/s: all 3 layouts in range 1 are measured,
        // and 130 <= 125 * 1.10 = 137.5, so margin prevents switching.
        base.series(TOKENS, 125.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 4), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 4), None);

        // Once (1, 4) drops to 105 tok/s (EWMA = 115.0), 130.0 > 115.0 * 1.10 = 126.5 -> switch to (2, 2).
        base.series(TOKENS, 105.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 4), Some((2, 2)));

        // Back on (2, 2), no re-exploration occurs and (2, 2) remains stable.
        base.series(TOKENS, 130.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 2), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 2), None);

        // Options of no listed layout belong to the operator and are left untouched.
        assert_eq!(tune_layout(&mut base, &mut layout, 8, 1), None);
    }

    /// Returning to a previously measured range reuses stored records across checkpointed engine
    /// epochs without re-exploring any layout.
    #[test]
    fn returning_to_measured_range_reuses_records_across_checkpoints_without_reexploring() {
        let mut base = Base::default();
        let mut layout = Parallelism::new(bounds());

        // First visit to range 1 (running = 32): measure (2, 1) = 100 -> explore (1, 2) = 150.
        base.series(RUNNING, 32.0);
        base.series(TOKENS, 100.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), Some((1, 2)));

        // Simulate epoch switch: daemon persists state and restores it on the new epoch.
        let snap = layout.save();
        let mut layout = Parallelism::new(bounds());
        layout.restore(snap);

        base.series(TOKENS, 150.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 2), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 2), None);

        // Load drops to range 0 (running = 4): measure (1, 2) = 40 -> explore (2, 1) = 80.
        base.series(RUNNING, 4.0);
        base.series(TOKENS, 40.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 2), Some((2, 1)));

        let snap = layout.save();
        let mut layout = Parallelism::new(bounds());
        layout.restore(snap);

        base.series(TOKENS, 80.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);

        // Second visit to range 1 (running = 32): immediately switches to (1, 2) from saved
        // records and never re-explores (2, 1) afterward.
        base.series(RUNNING, 32.0);
        base.series(TOKENS, 100.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), Some((1, 2)));

        let snap = layout.save();
        let mut layout = Parallelism::new(bounds());
        layout.restore(snap);

        base.series(TOKENS, 150.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 2), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 1, 2), None);
    }

    /// Exploration is strictly finite even if a proposed switch is refused, rolled back, or still
    /// preparing across subsequent periodic ticks.
    #[test]
    fn exploration_does_not_repeat_when_proposal_is_not_applied() {
        let mut base = Base::default();
        let mut layout = Parallelism::new(bounds());
        base.series(RUNNING, 32.0);
        base.series(TOKENS, 100.0);

        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), Some((1, 2)));
        // Deployment stayed on (2, 1): (1, 2) was already tried in range 1, so no repeat proposal.
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
    }

    /// Publishes each measured `(layout, range)` throughput as the `hlse_layout_tokens_per_second`
    /// gauge metric and keeps publishing restored records on subsequent epochs.
    #[test]
    fn publishes_per_layout_per_range_throughput_gauges() {
        let mut base = Base::default();
        let mut layout = Parallelism::new(bounds());
        base.series(RUNNING, 32.0);
        base.series(TOKENS, 100.0);

        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        assert_eq!(gauge_value(&base, 2, 1, 1), None);

        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), Some((1, 2)));
        assert_eq!(gauge_value(&base, 2, 1, 1), Some(100.0));

        // After switching epochs and restoring checkpoint state, gauges for previously measured
        // layouts are emitted alongside newly measured layouts.
        let snap = layout.save();
        let mut restored = Parallelism::new(bounds());
        restored.restore(snap);
        base.clear_metrics();
        base.series(TOKENS, 150.0);
        assert_eq!(tune_layout(&mut base, &mut restored, 1, 2), None);
        assert_eq!(gauge_value(&base, 2, 1, 1), Some(100.0));
        assert_eq!(tune_layout(&mut base, &mut restored, 1, 2), None);
        assert_eq!(gauge_value(&base, 2, 1, 1), Some(100.0));
        assert_eq!(gauge_value(&base, 1, 2, 1), Some(150.0));
    }

    /// Calls during update trials or lifecycle event bursts never advance the controller's window
    /// clock or propose options (avoiding accidental trial rollback).
    #[test]
    fn ignores_trial_and_lifecycle_event_calls() {
        let mut base = Base::default();
        let mut layout = Parallelism::new(bounds());
        base.series(RUNNING, 32.0);
        base.series(TOKENS, 100.0);

        // Seed both layouts so a normal periodic call on (2, 1) would propose (1, 2).
        layout.records.insert(
            (0, 1),
            Ewma {
                mean: 100.0,
                samples: 1,
            },
        );
        layout.records.insert(
            (1, 1),
            Ewma {
                mean: 150.0,
                samples: 1,
            },
        );
        layout.tried.insert((0, 1));
        layout.tried.insert((1, 1));

        let kept = Options {
            tensor_parallel_size: 1,
            data_parallel_size: 2,
            ..base.options_mut().clone()
        };
        base.set_trial(Some(Trial {
            kept,
            since: Instant::from_nanos(0),
            phase: TrialPhase::Trial,
            requests_ended: 0,
            requests_failed: 0,
        }));
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        assert_eq!(layout.calls, 0);
        base.set_trial(None);

        base.set_events(vec![Event {
            at: Instant::from_nanos(1),
            source: "engine".to_owned(),
            kind: "serving".to_owned(),
            labels: BTreeMap::new(),
        }]);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        assert_eq!(layout.calls, 0);
        base.set_events(Vec::new());

        // Normal periodic call immediately acts on stored records.
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), Some((1, 2)));
        assert_eq!(layout.calls, 1);
    }

    #[test]
    fn layout_checkpoint_roundtrip_preserves_records_tried_serving_and_calls() {
        let mut layout = Parallelism::new(bounds());
        layout.calls = 12;
        layout.serving = Some((1, 5));
        layout.records.insert(
            (0, 1),
            Ewma {
                mean: 123.5,
                samples: 4,
            },
        );
        layout.tried.insert((0, 1));
        layout.tried.insert((1, 1));
        let snap = layout.save();

        let mut restored = Parallelism::new(bounds());
        restored.restore(snap);
        assert_eq!(restored.calls, 12);
        assert_eq!(restored.serving, Some((1, 5)));
        assert_eq!(
            restored.records.get(&(0, 1)),
            Some(&Ewma {
                mean: 123.5,
                samples: 4,
            })
        );
        assert!(restored.tried.contains(&(0, 1)));
        assert!(restored.tried.contains(&(1, 1)));
    }

    #[test]
    fn layout_checkpoint_rejects_legacy_payload_and_prunes_out_of_bounds() {
        let mut layout = Parallelism::new(bounds());
        layout.calls = 7;
        layout.serving = Some((0, 3));

        // Legacy v2 payload must be ignored cleanly on restore.
        let legacy_v2 = hlse::encode_checkpoint(
            CHECKPOINT_MAGIC,
            2,
            &(
                99_u64,
                Option::<(u64, u64)>::None,
                Vec::<(u64, u64, u64, u64)>::new(),
            ),
        );
        layout.restore(legacy_v2);
        assert_eq!(layout.calls, 7);
        assert_eq!(layout.serving, Some((0, 3)));

        // Out-of-bounds indices from a wider layout/range table are pruned safely.
        let wider = hlse::encode_checkpoint(
            CHECKPOINT_MAGIC,
            CHECKPOINT_VERSION,
            &(
                15_u64,
                Some((9_u64, 10_u64)),
                vec![
                    (0_u64, 1_u64, 88.0_f64.to_bits(), 2_u64),
                    (5, 0, 50.0_f64.to_bits(), 1),
                ],
                vec![(0_u64, 1_u64), (5, 9)],
            ),
        );
        layout.restore(wider);
        assert_eq!(layout.calls, 15);
        assert_eq!(layout.serving, None);
        assert_eq!(layout.records.len(), 1);
        assert_eq!(layout.tried.len(), 1);
        assert!(layout.records.contains_key(&(0, 1)));
        assert!(layout.tried.contains(&(0, 1)));
    }

    /// Regression test (P0-2): an idle server continuously emits `running == 0.0` and
    /// `rate == 0.0`; across multiple full windows it must record zero samples, mark zero tried
    /// entries, and never trigger a spurious epoch switch.
    #[test]
    fn idle_server_with_zero_running_requests_records_nothing_and_never_switches() {
        let mut base = Base::default();
        let mut layout = Parallelism::new(bounds());
        base.series(RUNNING, 0.0);
        base.series(TOKENS, 0.0);

        for _ in 0..5 {
            assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), None);
        }
        assert!(
            layout.records.is_empty(),
            "idle windows must not pollute throughput records: {:?}",
            layout.records
        );
        assert!(
            layout.tried.is_empty(),
            "idle windows must not mark layouts tried: {:?}",
            layout.tried
        );

        // Once active traffic arrives (`running > 0.0`), normal measurement and exploration resume.
        base.series(RUNNING, 4.0);
        base.series(TOKENS, 120.0);
        assert_eq!(tune_layout(&mut base, &mut layout, 2, 1), Some((1, 2)));
        assert_eq!(layout.records.get(&(0, 0)).map(|r| r.mean), Some(120.0));
    }

    #[test]
    fn rejects_invalid_weight_margin_layouts_or_running_bounds() {
        for bad in [
            Bounds {
                weight: 0.0,
                ..bounds()
            },
            Bounds {
                weight: 1.5,
                ..bounds()
            },
            Bounds {
                weight: f64::NAN,
                ..bounds()
            },
            Bounds {
                margin: -0.1,
                ..bounds()
            },
            Bounds {
                margin: f64::NAN,
                ..bounds()
            },
            Bounds {
                layouts: vec![(0, 2)],
                ..bounds()
            },
            Bounds {
                running: vec![16.0, 16.0],
                ..bounds()
            },
            Bounds {
                running: vec![16.0, f64::NAN],
                ..bounds()
            },
        ] {
            let result = std::panic::catch_unwind(|| Parallelism::new(bad));
            assert!(result.is_err(), "invalid layout bounds must be rejected");
        }
    }
}
